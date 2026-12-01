#!/usr/bin/env bash
set -euo pipefail
git clone -q https://github.com/martejulie/electrodiffusive-network-model.git external-ednm
git -C external-ednm checkout -q 826c211c70d9027a4acb02202ca91a60de79a15d
test "$(git -C external-ednm rev-parse HEAD)" = 826c211c70d9027a4acb02202ca91a60de79a15d
python -m pip install 'numpy==1.26.4' 'scipy==1.12.0' 'numba==0.59.1'
python -m pip install -e external-ednm
python -c 'from ednm.aot_residual import residual; from ednm.aot_jacobian import jacobian'
