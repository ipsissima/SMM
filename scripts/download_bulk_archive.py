#!/usr/bin/env python3
"""Download the staged maintainer-only archive; verify exact bytes; no publication."""
import argparse, hashlib, json, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    m=json.loads((ROOT/"smm-i/results/bulk_archive_manifest.json").read_text())
    a.destination.mkdir(parents=True,exist_ok=True)
    for record in m["assets"]:
        name=record["name"]
        assert Path(name).name==name
        target=a.destination/name
        def valid(f):
            if not f.is_file() or f.stat().st_size!=record["size"]: return False
            with f.open("rb") as h:
                return hashlib.file_digest(h,"sha256").hexdigest()==record["sha256"]
        if not valid(target):
            temp=target.with_suffix(target.suffix+".part")
            with temp.open("wb") as out:
                subprocess.run(["gh","api","-H","Accept: application/octet-stream",f"repos/{m['repository']}/releases/assets/{record['id']}"],stdout=out,check=True)
            if not valid(temp): raise RuntimeError(f"Digest or length mismatch: {name}")
            temp.replace(target)
        print("verified",name,flush=True)
    print(f"Verified {m['asset_count']} staged files, {m['total_bytes']} bytes.")
if __name__=="__main__": main()
