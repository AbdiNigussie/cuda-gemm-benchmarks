"""Audit small checked-in evidence without requiring a simulator, GPU or FPGA license."""
import csv
import math
from pathlib import Path
import subprocess as sp
import sys
from xml.etree import ElementTree

if not __debug__:
    raise RuntimeError("run with assertions enabled")
root = Path(__file__).resolve().parents[1]
def table(name):
    with (root/"results"/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def script(directory, *cmd):
    sp.run([sys.executable,*cmd],cwd=directory,check=True,stdout=sp.DEVNULL)

def baseline():
    original = root/"archive/handoff/results"
    rerun = root/"archive/local-baseline"
    for path in original.iterdir():
        if path.name != "compile.txt":
            assert path.read_text()==(rerun/path.name).read_text(), path
    print("PASS stored handoff versus baseline results")

def gpu():
    script(root,"model.py","--check")
    script(root,"model.py","--host")
    script(root,"scaling.py")
    script(root,"hardware.py","--validate-repeats")
    def key(row):
        return tuple(row[k] for k in ("M","N","K","kernel"))
    timed={key(r):r["median_ms"] for r in table("timing.csv") if r["kernel"]!="cuBLAS_pedantic"}
    assert len(timed)==24
    for row in table("source_vs_device.csv"):
        assert timed.pop(key(row))==row["measured_median_ms"]
        assert int(row["model_total_sectors"])==int(row["model_A_sectors"])+int(row["model_B_sectors"])
    assert not timed
    print("PASS model / emulation / replay and previously measured device data (no GPU used for audit)")

baseline()
gpu()
for svg in (root/"results").glob("*.svg"):
    ElementTree.parse(svg)
