#!/usr/bin/env python3
"""Validate curated structure, provenance and source-copy identity."""
import argparse, json, re, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
V=json.loads((ROOT/"docs/versions.json").read_text())["refs"]
def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args],text=True).strip()
def tree(ref,prefix=""):
    result={}
    args=["ls-tree","-r",ref]+([prefix] if prefix else [])
    for line in git(*args).splitlines():
        info,path=line.split("\t",1)
        mode,kind,sha=info.split()
        result[path]=(mode,kind,sha)
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify-pinned-git",action="store_true",help="Requires all original source commits fetched.")
    a=p.parse_args()
    # Check first-party documentation links. Historical snapshots may contain
    # their original path conventions or absent upstream data.
    docs=[ROOT/"README.md",ROOT/"CHANGELOG.md",ROOT/"legacy/README.md",
          ROOT/"smm-i/README.md",ROOT/"smm-i/MATHEMATICS.md",ROOT/"smm-i/results/README.md",
          ROOT/"smm-ii/README.md",*sorted((ROOT/"docs").glob("*.md"))]
    for f in docs:
        for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)",f.read_text(encoding="utf-8")):
            if target.startswith(("https://","http://","#","mailto:")): continue
            local=target.split("#",1)[0]
            if local and not (f.parent/local).exists(): raise FileNotFoundError(f"{f}: {local}")
    assert (ROOT/"LICENSE").is_file()
    assert len(json.loads((ROOT/"smm-i/results/artifacts.json").read_text())["artifacts"])==24
    assert len(json.loads((ROOT/"smm-i/results/bulk_archive_manifest.json").read_text())["assets"])==38
    assert (ROOT/"smm-i/figures/final_discrimination.png").is_file()
    for name in ("final_fit_scores.csv","coverage_fit_scores.csv","stationarity_fit_scores.csv",
                 "strength_sweep_scores.csv","final_gate_summary.csv","numerical_summary.json"):
        assert (ROOT/"smm-i/results"/name).is_file()
    if a.verify_pinned_git:
        head=tree("HEAD")
        # Worktree can have generated additions; compare source files at HEAD.
        pairs=[("legacy","", "legacy/snapshot"),
               ("baseline","reproducibility","smm-i/baseline"),
               ("tangent","validation","smm-i/ednm/validation"),
               ("smmii","research/smm-ii","smm-ii/research"),
               ("v018","publication/smm-ii/smmii_v018","smm-ii/v0.18")]
        for name,source,dest in pairs:
            original=tree(V[name],source)
            for path,sig in original.items():
                target=dest+"/"+(path[len(source)+1:] if source else path)
                assert head.get(target)==sig,(name,path,target,head.get(target),sig)
            print("verified exact source copy",name,len(original))
        for name,filename in [("coverage","smm-i-coverage.yml"),("stationarity","smm-i-stationarity.yml"),("tangent","smm-i-tangent.yml")]:
            original=tree(V[name],".github/workflows/"+filename)
            assert head["smm-i/protocols/"+filename]==next(iter(original.values()))
    print("PASS: publication structure and first-party relative links")
if __name__=="__main__": main()
