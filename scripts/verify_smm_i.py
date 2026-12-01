#!/usr/bin/env python3
"""Verify the frozen 24 SMM-I archives; optionally regenerate derived tables and figures.

Checks response arrays and archived derivative/curvature audit records. Does
not re-simulate EDNM, recompute its raw inventory diagnostics, or certify global
optimality. Reported fixed-control scores (no raw arrays in fit ZIPs) are labeled
as such. Run with Python 3.13 and the root pinned requirements.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "smm-i" / "results"
UPSTREAM = "826c211c70d9027a4acb02202ca91a60de79a15d"
TANGENT = "0790a96bf5a876d500de0d47af669c1d06159a0a"
EXPECTED_CASES = {"native_four", "native_all", "reduced_four", "reduced_all"}
GATE = 1e-7

def close(a, b, *, rtol=1e-10, atol=1e-12):
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)

def metrics(k, v, ix):
    assert k.shape == v.shape and k.ndim == 2 and k.shape[1] == 7
    assert np.isfinite(k).all() and np.isfinite(v).all()
    r = np.r_[k[ix].ravel() / .001, v[ix].ravel() / .01]
    return dict(D2=float(r @ r), K_RMS_mM=float(np.sqrt(np.mean(k*k))),
                Vm_RMS_mV=float(np.sqrt(np.mean(v*v))),
                max_K_mM=float(np.max(abs(k))), max_Vm_mV=float(np.max(abs(v))))

def check_response(k, v, ix, score):
    m = metrics(k, v, ix)
    for key, value in m.items():
        close(value, score[key], rtol=1e-8, atol=1e-10 if key=="D2" else 1e-12)
    return m

def final_gate(z, d, artifact):
    assert z.read("driver_commit.txt").decode().strip() == TANGENT
    assert d["threshold"] == GATE and d["partial_failure"] is None
    trace = json.loads(z.read("trace.json"))
    cp = json.loads(z.read("checkpoint.json"))
    aud = json.loads(z.read("trajectory_audits.json"))
    lo, hi = np.asarray(d["bounds"])
    x = (np.array(d["weights"]) - lo) / (hi - lo)
    assert np.all(np.isfinite(x))
    margin = float(min(x.min(), (1-x).min()))
    assert margin > GATE and d["interior"]
    close(x, trace[-1]["x"], rtol=1e-12, atol=1e-14)
    close(cp["weights"], d["weights"], rtol=1e-12, atol=1e-14)
    g = np.asarray(d["gradient"])
    H = np.asarray(d["curvature"]["hessian"])
    assert g.shape == (12,) and H.shape == (12,12) and np.isfinite(H).all()
    close(H,H.T,rtol=0)
    ev = np.linalg.eigvalsh(H)
    close(ev,d["curvature"]["eigenvalues"])
    assert len(aud)==15 and d["trajectory_audits_complete"]
    close([a["direction"] for a in aud[:12]], np.eye(12))
    gs = np.asarray([a["gradient_fd"] for a in aud[:12]])
    assert gs.shape == (12,2)
    norm = float(np.max(abs(g)))
    independent = float(np.max(abs(gs)))
    disagreement = float(np.max(abs(gs[:,0]-gs[:,1])))
    match = float(np.max(abs(gs-g[:,None])))
    projected = float(np.max(abs(x-np.clip(x-g,0,1))))
    for key, value in [("gradient_inf",norm),("independent_gradient_inf",independent),
                       ("independent_gradient_disagreement",disagreement),
                       ("gradient_match",match),("projected_gradient_inf",projected)]:
        close(value,d[key],rtol=1e-10,atol=1e-14)
    for a in aud:
        v=np.asarray(a["direction"])
        close(a["gradient_tangent"],v@g,rtol=1e-9,atol=1e-14)
        close(a["curvature_tangent"],v@H@v)
    jerr=float(max(a["relative_J_error"] for a in aud))
    diff=float(d["curvature"]["two_resolution_spectral_disagreement"])
    err=float(max(abs(a["curvature_tangent"]-v) for a in aud for v in a["curvature_fd"]))
    close(err,d["curvature"]["max_directional_curvature_disagreement"])
    assert max(norm,independent,disagreement,match,projected)<=GATE and jerr<=1e-5
    assert np.isfinite(diff) and diff>=0
    assert ev[0]>max(10*diff,GATE) and err<max(.1*ev[0],1e-6)
    assert d["numerical_stationarity_gate"] and d["curvature"]["numerical_positive_curvature_gate"]
    assert d["first_and_second_order_gate"]
    for a in d["tangent_audits"]:
        assert a["binary_convention"]["maximum_tolerance_ratio"]<=1
        assert a["max_linear_backward_error"]<GATE
        assert a["max_second_linear_backward_error"]<GATE
        assert a["max_coloring_error"]<1e-11
    return dict(case=d["case"], artifact_id=artifact, train_D2=d["train_D2"],
                heldout_D2=d["heldout_D2"], gradient_inf=norm,
                independent_gradient_inf=independent,
                independent_gradient_disagreement=disagreement,
                gradient_match=match, projected_gradient_inf=projected,
                min_hessian_eigenvalue=float(ev[0]), max_hessian_eigenvalue=float(ev[-1]),
                curvature_resolution_disagreement=diff, max_directional_curvature_disagreement=err,
                max_relative_J_error=jerr, min_distance_to_bound=margin,
                stationarity_pass=True, positive_curvature_pass=True)

def write_csv(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def draw_figures(out, final, chosen, sweeps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,
        "axes.spines.right":False,"font.family":"DejaVu Sans","savefig.dpi":190})
    fig,axes=plt.subplots(2,2,figsize=(8.4,5.6),sharex=True,layout="constrained")
    src=np.arange(7)
    for i,d in enumerate(sorted((s for s in final if s["source_test"]),key=lambda s:s["mu"])):
        controls=chosen[d["mu"]]["controls"]["total_matched"]
        for j,(key,label) in enumerate([("K_RMS_mM","Potassium RMS (mM)"),("Vm_RMS_mV","Membrane voltage RMS (mV)")]):
            ax=axes[i,j]
            for h in d["source_test"]: ax.axvspan(h-.46,h+.46,color="#e7e9ed",zorder=0)
            ax.bar(src-.18,[controls[str(s)][key] for s in src],.36,color="#a5adb7",label="Strength-matched path")
            ax.bar(src+.18,[d["scores"][str(s)][key] for s in src],.36,color="#176b8a",label="Final four-source fit")
            ax.set_ylabel(label)
            ax.set_xticks(src)
            ax.grid(axis="y",alpha=.18); ax.set_axisbelow(True)
            ax.set_title(("Reduced" if d["mu"]<1 else "Native")+f" mobility (mu = {d['mu']:.3f})",loc="left")
            if i==1: ax.set_xlabel("Source site (gray = withheld)")
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.savefig(out/"final_discrimination.png",bbox_inches="tight")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.1,3.8),layout="constrained")
    ms=sorted(set(s["mu"] for s in sweeps))
    for chord in sorted(set(s["chord"] for s in sweeps))[1:]:
        ax.plot(ms,[sum(s["D2"] for s in sweeps if s["mu"]==m and s["chord"]==chord) for m in ms],"o-",label=f"{chord:.0%}")
    ax.set(xscale="log",yscale="log",xlabel="Glial mobility multiplier",ylabel="Aggregate weighted D²")
    ax.grid(alpha=.22); ax.legend(title="Chord fraction",frameon=False)
    fig.savefig(out/"strength_sweep.png",bbox_inches="tight")
    plt.close(fig)

def verify(archive_dir, output=None, figure_dir=None):
    manifest=json.loads((RESULTS/"artifacts.json").read_text())
    records=manifest["artifacts"]
    assert len(records)==manifest["artifact_count"]==24
    assert len({r["id"] for r in records})==24
    all_records=[]; coverage=[]; final=[]; stationarity=[]; sweeps=[]; gates=[]
    tables={s:[] for s in ("coverage","stationarity","tangent")}
    controls=[]; negative=[]; max_inventory=0.0
    for rec in records:
        p=archive_dir/f"{rec['id']}.zip"
        with p.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==rec["sha256"],p
        stage=rec["stage"]; aid=rec["id"]
        with zipfile.ZipFile(p) as z:
            assert z.testzip() is None
            assert z.read("pinned_source_commit.txt").decode().strip()==UPSTREAM
            d=json.loads(z.read("summary.json"))
            all_records.append({**rec,"summary":d})
            with np.load(io.BytesIO(z.read("responses.npz")),allow_pickle=False) as a:
                t=a["t"]
                assert t.ndim==1 and np.all(np.diff(t)>0)
                ix=np.array([np.argmin(abs(t-q)) for q in np.linspace(.1,.8,15)])
                if isinstance(d,list):
                    assert stage=="coverage" and len(d)==12
                    for s in d:
                        i=s["source"]; c=s["chord"]
                        k=a[f"K_{i}_{c}"]-a[f"control_K_{i}"]
                        v=a[f"V_{i}_{c}"]-a[f"control_V_{i}"]
                        check_response(k,v,ix,s)
                        sweeps.append(dict(artifact_id=aid,**s))
                        max_inventory=max(max_inventory,s["mass_error"])
                    continue
                close(t[ix],d["samples_s"],rtol=0)
                assert d["dt_s"]==.001 and d["noise_K_mM"]==.001 and d["noise_Vm_mV"]==.01
                train=d["source_train"]; test=d["source_test"]
                assert train in ([0,2,4,6],list(range(7)))
                assert test==[i for i in range(7) if i not in train]
                ds={}
                for i in range(7):
                    k=a[f"fit_K_{i}"]-a[f"target_K_{i}"]
                    v=a[f"fit_V_{i}"]-a[f"target_V_{i}"]
                    assert k.shape==v.shape==(len(t),7)
                    s=d["scores"][str(i)]
                    m=check_response(k,v,ix,s)
                    ds[i]=m["D2"]
                    row=dict(artifact_id=aid,case=d.get("case",d.get("kind")),
                             mu=d["mu"],start=d.get("start"),source=i,
                             set="train" if i in train else "withheld",candidate="fit",
                             validation="recomputed from saved arrays",**m,
                             reported_inventory_error=s["mass_error"])
                    tables[stage].append(row)
                    max_inventory=max(max_inventory,s["mass_error"])
                close(sum(ds[i] for i in train),d["train_D2"],rtol=1e-8)
                if "heldout_D2" in d:
                    close(sum(ds[i] for i in test),d["heldout_D2"],rtol=1e-8)
                if stage=="coverage":
                    assert d["success"]
                    coverage.append(d)
                    for name,ss in d["controls"].items():
                        for i,s in ss.items():
                            controls.append(dict(artifact_id=aid,case=d["kind"],mu=d["mu"],
                                start=d["start"],source=int(i),set="train" if int(i) in train else "withheld",
                                candidate=name,validation="reported; raw control arrays not retained in fit ZIP",**s))
                    if d["kind"]=="shared":
                        true=[d["ref_glial"][i][i+1] for i in range(6)]+[d["ref_ecs"][i][i+1] for i in range(6)]
                        error=float(np.max(abs(np.asarray(d["weights"])-true)))
                        assert error<1e-7
                        negative.append(dict(mu=d["mu"],max_weight_error=error,heldout_D2=sum(ds[i] for i in test)))
                elif stage=="stationarity":
                    assert not d["numerical_stationarity_gate"]
                    stationarity.append(d)
                else:
                    final.append(d)
                    gates.append(final_gate(z,d,aid))
                    print(d["case"],f"gradient={gates[-1]['gradient_inf']:.3e}",
                          f"lambda_min={gates[-1]['min_hessian_eigenvalue']:.8g}","PASS")
    assert len(coverage)==8 and len(sweeps)==96 and len(tables["coverage"])==56
    assert len(stationarity)==len(final)==4 and len(tables["tangent"])==len(tables["stationarity"])==28
    assert {d["case"] for d in final}=={d["case"] for d in stationarity}==EXPECTED_CASES
    assert len(negative)==2
    chosen={mu:min((d for d in coverage if d["kind"]=="independent" and d["mu"]==mu),key=lambda d:d["train_D2"]) for mu in (.17988168474408803,1.)}
    report=dict(archive_count=len(records),coverage_fitted_pairs=56,sweep_pairs=96,
                stationarity_pairs=28,final_pairs=28,final_gates=gates,
                negative_controls=negative,max_reported_inventory_error=max_inventory,
                records=all_records)
    if output is not None:
        output.mkdir(parents=True,exist_ok=True)
        for name,rows in [("coverage_fit_scores",tables["coverage"]+controls),
                          ("stationarity_fit_scores",tables["stationarity"]),
                          ("final_fit_scores",tables["tangent"]),
                          ("strength_sweep_scores",sweeps),("final_gate_summary",gates)]:
            write_csv(output/(name+".csv"),rows)
        (output/"numerical_summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    if figure_dir is not None:
        draw_figures(figure_dir,final,chosen,sweeps)
    print("PASS: 24 exact ZIPs; 56 initial + 28 intermediate + 28 final fit pairs; 96 sweep scores; 4 final first/second-order gates.")
    print("Saved-record audit only; no new solver or raw conservation replay.")
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives",type=Path,default=RESULTS/"archives")
    p.add_argument("--output",type=Path,help="Directory for regenerated tables/JSON; no output files by default.")
    p.add_argument("--figures",type=Path,help="Directory for regenerated figures.")
    a=p.parse_args()
    verify(a.archives,a.output,a.figures)
if __name__=="__main__": main()
