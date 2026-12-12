"""Deterministic compact SVG charts. Inputs are the checked CSVs only."""
from pathlib import Path
from html import escape
import csv
import math
import sys

ROOT=Path(__file__).resolve().parents[1]
C=["#105f97","#c14827","#07836e","#724aac","#34445a"]
RESULTS = ROOT / "results"

def data(f):
    with (RESULTS / (f + ".csv")).open() as stream:
        return list(csv.DictReader(stream))

def chart(path,title,caption,unit,ticks,axis,lines,bars=False,log=False):
    values=[v for _,line in lines for v in line if v is not None]
    assert all(math.isfinite(v) and v>=0 for v in values)
    scale=10**math.floor(math.log10(max(values)))
    upper=math.ceil(max(values)/scale)*scale
    low=math.floor(math.log10(min(values))) if log else 0
    if log: upper=math.ceil(math.log10(max(values)))
    def y(v):
        return 320-202*((math.log10(v) if log else v)-low)/(upper-low)
    def x(i):
        return 92+620*(i+(.5 if bars else 0))/(len(ticks) if bars else len(ticks)-1)
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="780" height="400" viewBox="0 0 780 400">',
         '<rect width="780" height="400" fill="#f9fbfd" rx="12"/>',
         '<g font-family="Arial, sans-serif" fill="#1d3246">']
    def label(x,y,s,size=13,anchor="start",bold=400):
        out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{bold}">{escape(str(s))}</text>')
    label(26,32,title,21,bold=700)
    label(26,54,caption,13)
    label(26,102,unit,12,bold=700)
    for i,(name,_) in enumerate(lines):
        u=34+i*720/len(lines)
        out.append(f'<rect x="{u}" y="70" width="11" height="11" rx="2" fill="{C[i]}"/>')
        label(u+17,80,name,13)
    ys=[10**i for i in range(low,upper+1)] if log else [upper*i/4 for i in range(5)]
    for tick in ys:
        p=y(tick)
        out.append(f'<path d="M92 {p}H722" stroke="#cfdae4"/>')
        label(80,p+4,f"{tick:g}",12,"end")
    for i,tick in enumerate(ticks):
        if len(ticks)<12 or not i%5:
            label(x(i),343,tick,12,"middle")
    for j,(name,line) in enumerate(lines):
        assert len(line)==len(ticks)
        prev=None
        for i,v in enumerate(line):
            if v is None:
                prev=None
                continue
            u,p=x(i),y(v)
            if bars:
                w=480/len(ticks)/len(lines)
                out.append(f'<rect x="{u+(j-len(lines)/2)*w:.2f}" y="{p:.2f}" width="{w-2:.1f}" height="{320-p:.2f}" fill="{C[j]}"><title>{v:g}</title></rect>')
            else:
                if prev:
                    out.append(f'<path d="M{prev} L{u:.1f} {p:.1f}" stroke="{C[j]}" stroke-width="2.4"/>')
                prev=f"{u:.1f} {p:.1f}"
                out.append(f'<circle cx="{u:.1f}" cy="{p:.1f}" r="3" fill="{C[j]}"><title>{v:g}</title></circle>')
    label(406,376,axis,14,"middle",600)
    out.append("</g></svg>")
    path.write_text("\n".join(out)+"\n",encoding="utf-8")

def gpu():
    rows=data("timing")
    assert len(rows)==30
    shapes=list(dict.fromkeys("×".join(r[x] for x in "MNK") for r in rows))
    device=(RESULTS/"device.txt").read_text().split(" sm_",1)[0].removeprefix("NVIDIA GeForce ")
    chart(RESULTS/"timing.svg","FP32 GEMM on the "+device,
          "Median of 25 CUDA-event batches, ten launches per batch. Resident buffers. Lower is faster.",
          "Time per launch (ms, log scale)",shapes,"M × N × K",
          [(name,[float(r["median_ms"]) for r in rows if r["kernel"]==name])
           for name in ("strided","coalesced","tiled","blocked","cuBLAS_pedantic")],True,True)

def cpu():
    rows=data("model")
    shapes=["32x32x32","37x65x29","64x64x64","17x35x71"]
    req={r["case"]:int(r["sectors"]) for r in rows}
    for other in ("host","replay"):
        assert req=={r["case"]:int(r["sectors"]) for r in data(other)}
    chart(RESULTS/"sectors.svg","Requested 32-byte sectors for FP32 input loads",
          "Source model cross-checked against kernel emulation and RTL replay. Cache effects excluded.",
          "Sectors (log scale)",shapes,"M × N × K",
          [(name,[req[name+"_"+s] for s in shapes]) for name in ("strided","coalesced","tiled","blocked")],True,True)


if __name__ == "__main__":
    if sys.argv[1:]==["gpu"]: gpu()
    else: cpu()
