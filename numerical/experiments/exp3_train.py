"""Train a fixed-architecture [24,24] ReLU base net for an Exp-3 sweep system, and export ONNX.

The architecture is held fixed across the dimension sweep so that the enclosure-construction cost
scales with the input dimension alone. Fit quality is secondary here: the enclosure is a property
of the last-layer features over the off-region, not of the approximation error.

Usage:  python -u -m numerical.experiments.exp3_train <ClassName> [epochs]
        e.g.  python -u -m numerical.experiments.exp3_train VortexShedding3D 5000
"""
from __future__ import annotations

import contextlib
import io
import sys
import warnings

import numpy as np
import torch

from certified_neural_approximations import dynamics as dyn_mod
from certified_neural_approximations.train_nn import train_nn
from numerical.models.networks import ReLUNetwork
from numerical.systems.dynamics import wrap

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES
ARCH = [24, 24]


def export_onnx(net, path, dim):
    seq = net.to_torch().float()
    dummy = torch.randn(1, dim, dtype=torch.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(seq, dummy, path, input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {0: "b"}, "output": {0: "b"}}, dynamo=False)


def main():
    cls_name = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    dyn = getattr(dyn_mod, cls_name)()
    dyn.hidden_sizes = ARCH
    spec = wrap(dyn)
    print(f"training {spec.name} ({spec.dim}D) arch={ARCH} epochs={epochs} on "
          f"{list(zip(spec.domain.lo, spec.domain.hi))}", flush=True)

    torch.manual_seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        model = train_nn(dynamics_model=dyn, num_epochs=epochs)
    net = ReLUNetwork.from_torch(model)

    rng = np.random.default_rng(0)
    pts = rng.uniform(spec.domain.lo, spec.domain.hi, size=(30000, spec.dim))
    err = float(np.max(np.abs(spec.f(pts) - net.forward(pts))))
    path = f"{RES}/exp3_{spec.name}.onnx"
    export_onnx(net, path, spec.dim)
    print(f"done: {spec.name} n_L={net.n_L} sampled max|f-N|={err:.3f} -> exp3_{spec.name}.onnx",
          flush=True)


if __name__ == "__main__":
    main()
