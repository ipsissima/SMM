#!/usr/bin/env python3
"""Ensure committed SMM-I score tables match independently regenerated outputs."""
import csv, json, math, tempfile
from pathlib import Path
from verify_smm_i import RESULTS,verify
def same(a,b):
    if isinstance(a,bool) or isinstance(b,bool):
        assert type(a)==type(b) and a==b
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)):
        assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12),(a,b)
    elif isinstance(a,dict):
        assert isinstance(b,dict) and set(a)==set(b)
        for k in a: same(a[k],b[k])
    elif isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b)
        for x,y in zip(a,b): same(x,y)
    else: assert a==b,(a,b)
def csv_rows(p):
    def numeric(v):
        try:return float(v)
        except (ValueError,TypeError):return v
    with p.open(newline="",encoding="utf-8") as f:
        return [{k:numeric(v) for k,v in row.items()} for row in csv.DictReader(f)]
with tempfile.TemporaryDirectory() as tmp:
    out=Path(tmp)
    verify(RESULTS/"archives",out)
    for p in out.glob("*.csv"):
        same(csv_rows(p),csv_rows(RESULTS/p.name))
    same(json.loads((out/"numerical_summary.json").read_text()),json.loads((RESULTS/"numerical_summary.json").read_text()))
print("PASS: committed SMM-I derived results agree with regenerated results.")
