#!/usr/bin/env python3
"""Retrieve original workflow ZIPs while available; never replace by reconstructed ZIPs."""
import hashlib, json, subprocess, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/"smm-i/results"
M=json.loads((R/"artifacts.json").read_text())
D=R/"archives"
D.mkdir(parents=True,exist_ok=True)
for record in M["artifacts"]:
    p=D/f"{record['id']}.zip"
    def valid(q):
        if not q.is_file(): return False
        with q.open("rb") as stream:
            return hashlib.file_digest(stream,"sha256").hexdigest()==record["sha256"]
    if not valid(p):
        tmp=p.with_suffix(".part")
        with tmp.open("wb") as out:
            subprocess.run(["gh","api",f"repos/{M['repository']}/actions/artifacts/{record['id']}/zip"],stdout=out,check=True)
        if not valid(tmp):
            raise RuntimeError(f"Original ZIP digest mismatch for {record['id']}")
        tmp.replace(p)
    with zipfile.ZipFile(p) as z:
        if z.testzip() is not None: raise RuntimeError(f"Corrupt archive {p}")
    print("verified",record["stage"],record["id"],flush=True)
