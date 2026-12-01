#!/usr/bin/env bash
set -euo pipefail
python validation/graph_extensions/patch_source_solver.py external-ednm
python - <<'PY'
from pathlib import Path
p=Path('external-ednm/src/ednm/solver.py')
s=p.read_text()
old='dt = 5e-5                # time step'
assert s.count(old)==1
s=s.replace(old,'dt = 0.001                # initial fitting resolution')
old='        rsd = norm(Res, np.inf)'
assert s.count(old)==1
s=s.replace(old,
    '        source_rate = stimulus_protocol.get("kcl_rate_tissue", 0.0)\n'
    '        if round(0.08/dt) <= round(t/dt) < round(0.28/dt):\n'
    '            i = stimulus_protocol.get("kcl_site", 0)\n'
    '            for ion in (1, 2):\n'
    '                Res[int(jc_s[ion][2] + N_unknowns_unit*i)] += dt*source_rate/model.gamma_m\n'+old)
p.write_text(s)
# Avoid printing multi-megabyte logs for every optimization call;
# preserve convergence check in the actual Newton loop.
old='    alpha = [alpha_s[0:-1], alpha_d[0:-1]]'
assert s.count(old)==1
s=s.replace(old,'    if rsd >= tol and N_iter >= itermax: raise RuntimeError("Unconverged Newton step")\n'+old)
p.write_text(s)
PY
