#!/usr/bin/env python3
"""Replay an original final SMM-I case in a fresh scratch checkout of EDNM."""
import argparse, hashlib, json, os, platform, shutil, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PIN="826c211c70d9027a4acb02202ca91a60de79a15d"
DRIVER="0790a96bf5a876d500de0d47af669c1d06159a0a"
CASES={"native_four":("1.0","four"),"native_all":("1.0","all"),
       "reduced_four":("0.17988168474408803","four"),"reduced_all":("0.17988168474408803","all")}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=CASES)
    p.add_argument("--workdir",type=Path)
    p.add_argument("--prepare-only",action="store_true")
    a=p.parse_args()
    if sys.version_info[:2]!=(3,10) or platform.system()!="Linux" or platform.machine() not in ("x86_64","AMD64"):
        p.error("The original upstream AOT solver requires Linux x86_64 and CPython 3.10; use a separate virtual environment.")
    work=(a.workdir or ROOT/"work"/"ednm"/a.case).resolve()
    work.mkdir(parents=True,exist_ok=True)
    marker=work/"prepared.json"
    env=os.environ.copy()
    mu,kind=CASES[a.case]
    env.update(CASE=a.case,MU=mu,KIND=kind,PYTHONPATH=str(work/"validation/graph_extensions"),
               OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    env["PATH"]=str(Path(sys.executable).parent)+os.pathsep+env["PATH"]
    def run(args,**kw):
        return subprocess.run(args,cwd=work,env=env,check=True,**kw)
    if not marker.exists():
        if any(work.iterdir()):
            p.error("Scratch directory is not empty and has no preparation marker. Choose a new --workdir.")
        shutil.copytree(HERE/"validation",work/"validation")
        run(["bash",str(HERE/"install_reference.sh")])
        run(["bash",str(HERE/"patch_reference.sh")])
        diff=run(["git","-C","external-ednm","diff","--","src/ednm/solver.py"],capture_output=True).stdout
        marker.write_text(json.dumps({"upstream":PIN,"driver":DRIVER,"python":sys.executable,
                                      "source_diff_sha256":hashlib.sha256(diff).hexdigest()},indent=2)+"\n")
    else:
        m=json.loads(marker.read_text())
        assert m["upstream"]==PIN and m["driver"]==DRIVER
        assert m["python"]==sys.executable, "Use the same Python environment as preparation"
        diff=run(["git","-C","external-ednm","diff","--","src/ednm/solver.py"],capture_output=True).stdout
        assert hashlib.sha256(diff).hexdigest()==m["source_diff_sha256"]
    assert run(["git","-C","external-ednm","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip()==PIN
    for f in (HERE/"validation").rglob("*.py"):
        assert f.read_bytes()==(work/"validation"/f.relative_to(HERE/"validation")).read_bytes(),f
    if a.prepare_only:
        print("Prepared exact pinned source and graph/neutral-KCl patch at",work)
        return
    out=work/"output"
    if out.exists() and any(out.iterdir()):
        p.error("Existing output will not be overwritten. Choose a fresh --workdir.")
    out.mkdir(exist_ok=True)
    try:
        run([sys.executable,"validation/graph_extensions/smm_i_tangent_fit.py"])
    finally:
        (out/"driver_commit.txt").write_text(DRIVER+"\n")
        (out/"pinned_source_commit.txt").write_text(PIN+"\n")
        (out/"source.diff").write_bytes(diff)
        (out/"versions.txt").write_bytes(run([sys.executable,"-m","pip","freeze"],capture_output=True).stdout)
        for name in ("smm_i_discrete_tangent.py","smm_i_tangent_fit.py"):
            shutil.copyfile(work/"validation/graph_extensions"/name,out/name)
    print("Replay output:",out)
if __name__=="__main__": main()
