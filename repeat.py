"""Independent process reruns of the same hot-buffer benchmark. Preserve first-run data."""
import csv
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
from hardware import validate

base=Path("results")
dest=base/"repeats"
dest.mkdir(exist_ok=True)

def rerun(i):
    with tempfile.TemporaryDirectory(dir="build") as path:
        p=Path(path)
        (p/"results").mkdir()
        with open(p/"results/timing.csv","w") as f,open(p/"results/device.txt","w") as log:
            subprocess.run([Path("gemm").resolve()],stdout=f,stderr=log,cwd=p,check=True,timeout=300)
        subprocess.run(["python3",Path("hardware.py").resolve(),"--validate"],check=True,cwd=p)
        for name in ("samples.csv","timing.csv","device.txt"):
            shutil.copyfile(p/"results"/name,dest/f"{i}_{name}")


def check():
    all_runs={}
    for i in range(3):
        path=base/"timing.csv" if not i else dest/f"{i}_timing.csv"
        with open(path) as f:
            for r in csv.DictReader(f):
                key=tuple(r[k] for k in ["M","N","K","kernel"])
                all_runs.setdefault(key,[]).append(float(r["median_ms"]))
    assert len(all_runs)==30 and all(len(v)==3 for v in all_runs.values())
    with (dest/"stability.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["M","N","K","kernel","primary_ms","repeat1_ms","repeat2_ms","middle_ms"])
        for key,v in all_runs.items():
            w.writerow(list(key)+v+[statistics.median(v)])

if __name__=="__main__":
    validate()
    Path("build").mkdir(exist_ok=True)
    for i in (1,2):
        rerun(i)
    check()
