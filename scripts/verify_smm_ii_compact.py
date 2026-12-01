#!/usr/bin/env python3
"""Audit the SMM-II compact v0.18 record, not the missing raw graph arrays."""
import argparse, csv, json, math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/"smm-ii"
FIELDS="n sites graphs training_graphs withheld_graphs amplitude boundary age axial_steps R_target_MOhm R_test_MOhm R_fixed_anchor_MOhm relative_RMS matched_2mV_RMS_mV calibrated_200pA_RMS_mV P11_fixed_shunt_RMS_mV Rin6mature_RMS_mV".split()
def near(x,y):
    assert math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-12),(x,y)
def make_rows():
    data=json.loads((D/"v0.18/compact_summary.json").read_text())
    designs={(15,32,.5,"clamped"),(15,32,1.,"differential"),
             (31,32,.5,"clamped"),(31,32,1.,"differential"),(31,64,1.,"clamped")}
    assert len(data)==5 and {(d["n"],d["graphs"],d["amplitude"],d["boundary"]) for d in data}==designs
    rows=[];count=0
    for d in data:
        assert d["sites"]==d["n"]**3
        assert d["max_linear_residual"]<=1e-10 and d["max_symmetry_error"]<=1e-8
        expected=[11,21] if (d["n"],d["boundary"])==(31,"differential") else [7,9,10,11,12,15,21]
        assert [r["day"] for r in d["rows"]]==expected
        count+=d["graphs"]*len(expected)
        by_day={r["day"]:r for r in d["rows"]}
        for i in ("1","2","3"):
            assert by_day[11]["axial"][i]["relative"]<by_day[21]["axial"][i]["relative"]
        for r in d["rows"]:
            near(r["R_fixed_anchor_MOhm"],r["R_test_MOhm"]*r["g_age_fit_nS"]/r["g_P11_anchor_nS"])
            near(r["local_200pA_mean_mV"],.2*r["R_test_MOhm"])
            near(r["local_equalized_current_pA"],2000/r["R_target_MOhm"])
            for i in (1,2,3):
                a=r["axial"][str(i)]
                near(a["matched_2mV"],2*a["relative"])
                near(a["calibrated_200pA"],a["P11_anchor_fixed_shunt_200pA"]*r["g_P11_anchor_nS"]/r["g_age_fit_nS"])
                near(a["Rin6mature_200pA"],a["calibrated_200pA"]*(6/9.7 if r["day"]==21 else 1))
                rows.append(dict(zip(FIELDS,[d["n"],d["sites"],d["graphs"],d["graphs"]//2,d["graphs"]//2,d["amplitude"],d["boundary"],r["day"],i,r["R_target_MOhm"],r["R_test_MOhm"],r["R_fixed_anchor_MOhm"],a["relative"],a["matched_2mV"],a["calibrated_200pA"],a["P11_anchor_fixed_shunt_200pA"],a["Rin6mature_200pA"]])))
    assert count==1184 and len(rows)==90
    validation=json.loads((D/"v0.18/large_validation.json").read_text())
    assert len(validation)==10
    for key,value in validation.items():
        assert 0<=value<(1e-11 if key.startswith("tracer_") else 1e-9)
    return rows
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    rows=make_rows()
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=FIELDS,lineterminator="\n")
            w.writeheader();w.writerows(rows)
    else:
        with (D/"results/paired_recording_summary.csv").open(newline="",encoding="utf-8") as f:
            got=list(csv.DictReader(f))
        assert len(got)==len(rows)
        for actual,expected in zip(got,rows):
            assert list(actual)==FIELDS
            for key,v in expected.items():
                if isinstance(v,str): assert actual[key]==v
                else: near(float(actual[key]),v)
    print("PASS: SMM-II compact records, 5 designs, 1184 reported graph-age combinations, 90 axial summary rows, 15 relative-order comparisons.")
    print("Compact-record consistency only; original graph-level arrays were not recovered or rerun.")
if __name__=="__main__": main()
