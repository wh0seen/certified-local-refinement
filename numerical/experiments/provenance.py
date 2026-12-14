"""Environment + hyperparameter provenance for the numerical experiments (Appendix C).

The introductory paragraph of the Numerical Results section promises full experimental details in
the appendix. This module captures them without guesswork: the exact software/hardware
environment, and the full configuration of every stage (base-net training, adapter training, the
MILP separation oracle, the OSQP projection, the reachability LP, and the Marabou certifier). The
``CONFIG`` dict is the single source of truth for the hyperparameters the experiment scripts use,
so what runs and what the appendix reports cannot drift apart.

Usage:
    from numerical.experiments.provenance import CONFIG, save
    save(f"{RESULTS}/exp1_provenance.json", CONFIG)   # {env, config}

Run directly to (re)write the shared provenance file for the current environment:
    python -u -m numerical.experiments.provenance
"""
from __future__ import annotations

import json
import os
import platform
import sys


def env_info() -> dict:
    info = dict(python=sys.version.split()[0], platform=platform.platform(),
                machine=platform.machine(), cpu_count=os.cpu_count())
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if "model name" in line:
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    for mod in ("numpy", "torch", "scipy", "onnx", "onnxruntime", "osqp"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    try:
        import maraboupy
        info["maraboupy"] = getattr(maraboupy, "__version__", "unknown")
    except Exception:
        pass
    return info


CONFIG = dict(
    system=dict(name="VanDerPol", mu=1.0, domain=[[-3.0, 3.0], [-3.0, 3.0]],
                field="f(x) = (x2, mu*(1-x1^2)*x2 - x1)"),
    base_net=dict(arch=[24, 24], activation="ReLU",
                  trainer="certified_neural_approximations.train_nn",
                  optimizer="AdamW", lr=1e-3, weight_decay=1e-4,
                  scheduler="CosineAnnealingLR", eta_min=1e-6,
                  loss="MSE + 0.001 * max|output-target|", batch_size=4096,
                  data="fresh uniform samples on the domain, resampled every 50 epochs",
                  num_epochs=4000, seed=0),
    adapter=dict(d=16,
                 form="Phi(x) = W_out * W_up * ReLU(W_down h_L + b_down); M = W_out W_up",
                 W_up_init="zero (Phi = 0 at start)",
                 loss="LSE surrogate  tau*(logsumexp(e/tau) - log N)  of the max error",
                 tau="auto: max(1e-4, 0.05 * e0)", optimizer="Adam", lr=1e-2,
                 scheduler="CosineAnnealingLR", eta_min="lr * 1e-2",
                 n_samples=4000, epochs=1500, patience=300, project_every=5, margin=0.0,
                 restarts=4,
                 model_selection="best FEASIBLE state, scored after projection, initialised at "
                                 "Phi=0 so the result is never worse than doing nothing"),
    enclosure_oracle=dict(
        kind="exact ReLU MILP separation (CEGIS), interleaved with training (Section 5.3)",
        encoding="big-M exact ReLU (Tjeng et al. 2019)", bounds="interval bound propagation",
        solver="scipy.optimize.milp (HiGHS)", max_rounds=20, oracle_time_limit_s=8.0,
        stop="mu <= 0 (no separating feature)"),
    projection=dict(what="Euclidean projection of each neuron onto Omega(H_off) (Section 5.4)",
                    solver="OSQP", eps_abs=1e-9, eps_rel=1e-9, max_iter=20000, polish=False,
                    schedule="every project_every epochs, and always once at the end"),
    reach_lp=dict(question="is h_L(x) in conv(H_off)?", solver="scipy.optimize.linprog (HiGHS)"),
    certifier=dict(
        engine="Mathiesen et al. 2025: certified first-order Taylor models + Marabou, "
               "adaptive box splitting",
        tiling=[6, 6], n_boxes=36, split_cap=300, bisection_steps=7,
        per_box_eps="smallest target the box certifies, located by bisection",
        hi_scale=1.6, hi_floor=0.03),
    floors=dict(frozen="largest base error over sampled points certified frozen by the reach LP",
                curvature="kappa*T^2 / (16 (r+1)^2 (d+1)^2); r from a 1-D activation sweep, "
                          "kappa a certified bound on f''",
                reach_samples=3000),
)


def save(path: str, config: dict = CONFIG) -> str:
    with open(path, "w") as fh:
        json.dump(dict(env=env_info(), config=config), fh, indent=2)
    return path


if __name__ == "__main__":
    from numerical.paths import RESULTS as RES
    p = save(f"{RES}/experiment_provenance.json")
    print(f"env: {json.dumps(env_info())}", flush=True)
    print(f"saved -> {p}", flush=True)
