"""Build for the visible device, validate, time, then attempt optional counters."""
import csv
import io
import math
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys

out=Path("results")
out.mkdir(exist_ok=True)
tools=["nvidia-smi","nvcc","compute-sanitizer","ncu"]
kernels=["strided","coalesced","tiled","blocked","cuBLAS_pedantic"]
metrics=["l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
         "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
         "dram__bytes_read.sum","dram__bytes_write.sum",
         "sm__warps_active.avg.pct_of_peak_sustained_active","launch__registers_per_thread",
         "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
         "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
         "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
         "smsp__warp_issue_stalled_barrier_per_warp_active.pct"]


def command(args,required=True):
    p=sp.run(args,text=True,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=600)
    if p.returncode and required:
        raise RuntimeError(f"{args}: {p.stdout[-2000:]}")
    return p.returncode,p.stdout


def validate(prefix=""):
    if not __debug__:
        raise RuntimeError("enable assertions")
    with open(out/(prefix+"samples.csv")) as f:
        samples=list(csv.DictReader(f))
    with open(out/(prefix+"timing.csv")) as f:
        rows=list(csv.DictReader(f))
    assert len(samples)==750 and len(rows)==30
    assert len({(r["M"],r["N"],r["K"],r["kernel"]) for r in rows})==30
    for row in rows:
        match=[s for s in samples if all(row[k]==s[k] for k in ("M","N","K","kernel"))]
        assert len(match)==25 and sorted(int(s["round"]) for s in match)==list(range(25))
        assert all((int(s["round"])+int(s["position"]))%5==kernels.index(row["kernel"]) for s in match)
        values=sorted(float(s["ms"]) for s in match)
        assert 0<values[0] and all(map(math.isfinite,values))
        for key,i in [("p10_ms",2),("median_ms",12),("p90_ms",22)]:
            assert math.isclose(values[i],float(row[key]),rel_tol=1e-6)
        gflops=2*int(row["M"])*int(row["N"])*int(row["K"])/1e6/values[12]
        assert math.isclose(gflops,float(row["median_GFLOPs"]),rel_tol=1e-6)
    sp.run([sys.executable,Path(__file__).with_name("summarize.py"),out/(prefix+"timing.csv")],check=True)


def validate_repeats():
    medians = {}
    for i in range(3):
        prefix = f"repeats/{i}_" if i else ""
        validate(prefix)
        with open(out/(prefix+"timing.csv")) as f:
            for row in csv.DictReader(f):
                key = tuple(row[k] for k in ("M","N","K","kernel"))
                medians.setdefault(key, []).append(float(row["median_ms"]))
    with open(out/"repeats/stability.csv") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in ("M","N","K","kernel"))
            group = medians.pop(key)
            assert group == [float(row[k]) for k in ("primary_ms","repeat1_ms","repeat2_ms")], (
                "Mixed timing runs. Use make repeat to regenerate all three.", key)
            assert float(row["middle_ms"]) == sorted(group)[1]
    assert not medians


def profile():
    status=[]
    with (out/"counters.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["kernel","M","N","K","device_symbol","metric","unit","value"])
        if not shutil.which("ncu"):
            status.append("SKIP ncu unavailable")
        else:
            for name in kernels[:-1]:
                args=["ncu","--csv","--page","raw","--print-units","base",
                      "--clock-control","none","--metrics",",".join(metrics),
                      "./gemm","--profile",name,"256","256","256"]
                rc,raw=command(args,False)
                # Keep verbose profiler logs and paths local.
                Path("build").mkdir(exist_ok=True)
                Path("build",name+".ncu.log").write_text(raw)
                if rc or "==ERROR==" in raw:
                    reason=next((x for x in raw.splitlines() if "ERROR" in x),f"exit {rc}")
                    status.append(f"{name} unavailable: {reason[:280]}")
                    if "ERR_NVGPUCTRPERM" in raw: break
                    continue
                table=list(csv.reader(io.StringIO("\n".join(x for x in raw.splitlines() if x.startswith('"')))))
                hdr=next(i for i,x in enumerate(table) if "Kernel Name" in x)
                cols,units=table[hdr:hdr+2]
                launches=table[hdr+2:]
                assert len(launches)==1
                for data in launches:
                    symbol=data[cols.index("Kernel Name")]
                    assert (name if name in ("tiled","blocked") else "direct") in symbol
                    for m in metrics:
                        if m in cols:
                            idx=cols.index(m)
                            writer.writerow([name,256,256,256,symbol,m,units[idx],data[idx].replace(",","")])
                status.append(name+" collected, n/a means unsupported")
    (out/"profile.txt").write_text("\n".join(status)+"\n")
    print(*status,sep="\n")


def run():
    if not __debug__: raise RuntimeError("enable assertions")
    if os.getenv("CUDA_VISIBLE_DEVICES","0")!="0":
        raise RuntimeError("select physical GPU 0 for matching metadata")
    query=["nvidia-smi","-i","0","--query-gpu=name,compute_cap,driver_version,pstate,temperature.gpu,clocks.current.sm,clocks.current.memory,power.draw,power.limit","--format=csv"]
    before=command(query)[1]
    arch=before.splitlines()[1].split(",")[1].strip().replace(".","")
    if not arch.isdigit(): raise RuntimeError("no compute capability")
    versions=[command([tool,"--version"])[1] if shutil.which(tool) else tool+" unavailable" for tool in tools[1:]]
    versions.append(command(["g++","--version"])[1].splitlines()[0])
    build=command(["make","-B","gemm","ARCH=sm_"+arch])[1]
    (out/"compile.txt").write_text(build)
    small=command(["./gemm","--small"])[1]
    (out/"small.txt").write_text(small)
    if shutil.which("compute-sanitizer"):
        rc,san=command(["compute-sanitizer","--tool","memcheck","--error-exitcode","9","./gemm","--small"],False)
        (out/"sanitizer.txt").write_text(san[-1200:])
        if ("Failed to initialize WDDM debugger interface" in san
                and "Device not supported" in san and "PASS 9 shapes" in san
                and "ERROR SUMMARY: 2 errors" in san):
            print("SKIP memcheck unavailable under this WDDM configuration. See sanitizer.txt")
        elif rc or "ERROR SUMMARY: 0 errors" not in san:
            raise RuntimeError(san[-1200:])
    else:
        (out/"sanitizer.txt").write_text("SKIP compute-sanitizer unavailable\n")
    sp.run(["make","run","ARCH=sm_"+arch],check=True)
    validate()
    (out/"hardware.txt").write_text("\n".join(versions)+"\nBefore build\n"+before+"After timing\n"+command(query)[1])
    profile()
    from scaling import join
    join()
    sp.run([sys.executable,"tools/plot.py","gpu"],check=True)

if __name__=="__main__":
    if sys.argv[1:] == ["--validate"]: validate()
    elif sys.argv[1:] == ["--validate-repeats"]: validate_repeats()
    elif not sys.argv[1:]: run()
    else: raise SystemExit("use hardware.py [--validate|--validate-repeats]")
